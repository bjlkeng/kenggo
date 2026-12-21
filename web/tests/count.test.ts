import test from 'node:test'
import assert from 'node:assert/strict'
import {empty, letters} from '../src/game.ts'
import {count, mark, regionAt, unmarked} from '../src/count.ts'
import {scoringBoard as board} from './scoring-board.ts'

const at = (column: string, row: number) => (19 - row) * 19 + letters.indexOf(column)
const d6 = at('D', 6)
const centre = at('G', 13)
const lower = at('C', 5)
const frame = {...empty, board}

test('a lone intruder at D6 no longer cancels the two White regions it touches', () => {
  const estimate = count(frame)
  assert.deepEqual(estimate.marks.dead, [d6])
  assert.deepEqual(estimate.score, {B: 124, W: 95.5})
  assert.deepEqual([estimate.leader, estimate.margin], ['B', 28.5])
  assert.equal(estimate.territory[centre], 'W')
  assert.equal(estimate.territory[d6], 'W')
  assert.equal(estimate.territory[lower], 'W')
  assert.equal(estimate.territory[at('M', 14)], undefined)
  assert.equal(estimate.territory[at('C', 10)], undefined)
  assert.deepEqual(count(frame, mark(board, unmarked, d6)).score, {B: 124, W: 95.5})
})

test('a stone with an escape route is left alive, and both colors use the same test', () => {
  const cells = Array.from(board)
  cells[at('G', 15)] = 'B'
  const escape = count({...frame, board: cells.join('')})
  assert.deepEqual(escape.marks.dead, [])
  assert.equal(escape.territory[centre], undefined)
  const reversed = board.replace(/[BW]/g, c => c === 'B' ? 'W' : 'B')
  const swapped = count({...frame, board: reversed})
  assert.deepEqual(swapped.score, {B: 89, W: 130.5})
  assert.deepEqual([swapped.leader, swapped.margin], ['W', 41.5])
})

test('shared liberties and open boards do not trigger automatic removal', () => {
  const corner = Array.from(empty.board)
  for (const p of [0, 21, 39]) corner[p] = 'B'
  for (const p of [2, 20, 38]) corner[p] = 'W'
  const shared = count({...frame, board: corner.join('')})
  assert.deepEqual(shared.marks.dead, [])
  assert.equal(shared.territory[1], undefined)
  assert.equal(shared.territory[19], undefined)

  const open = Array.from(empty.board)
  open[180] = 'B'
  for (const p of [160, 162, 179, 181, 198, 200]) open[p] = 'W'
  assert.deepEqual(count({...frame, board: open.join('')}).marks.dead, [])
})

test('restoring D6 splits the region and lets the player assign just the 68 central points', () => {
  const restored = mark(board, count(frame).marks, d6)
  assert.deepEqual(count(frame, restored).score, {B: 124, W: 21.5})
  assert.equal(regionAt(board, restored, centre).length, 68)
  const white = mark(board, restored, centre, 'W')
  assert.deepEqual(count(frame, white).score, {B: 124, W: 89.5})
  assert.equal(count(frame, white).territory[lower], undefined)
  const black = mark(board, white, at('F', 19), 'B')
  assert.deepEqual(count(frame, black).score, {B: 192, W: 21.5})
  assert.equal(count(frame, black).territory[centre], 'B')
  assert.deepEqual(mark(board, black, centre, 'auto'), restored)
})

test('merging and splitting clear affected assignments only and keep the prisoner separate', () => {
  const eye = at('N', 17)
  const separate = mark(board, unmarked, eye, 'neutral')
  const centreOnly = mark(board, separate, centre, 'B')
  const merged = mark(board, centreOnly, d6)
  assert.deepEqual(merged.owners, separate.owners)
  assert.equal(regionAt(board, merged, centre).length, 73)
  const neutral = mark(board, merged, lower, 'neutral')
  assert.deepEqual(count(frame, neutral).score, {B: 124, W: 20.5})
  assert.deepEqual(mark(board, neutral, centre, 'auto'), merged)
  assert.deepEqual(mark(board, neutral, d6), separate)
})

test('legacy counts preserve the original choices until reset', () => {
  const saved = {dead: [], neutral: [at('N', 17), at('N', 16)]}
  const loaded = count(frame, saved)
  assert.deepEqual(loaded.score, {B: 124, W: 19.5})
  assert.equal(loaded.marks.owners[at('N', 17)], 'neutral')
  assert.deepEqual(count(frame, loaded.marks), loaded)
})
