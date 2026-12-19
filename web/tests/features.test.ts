import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {PASS, type Game} from '../src/game.ts'
import {policyInput} from '../src/inputs.ts'
import {loadEncoder} from '../src/features.ts'
import {replay} from '../src/rules.ts'

const dist = new URL('../../dist/play/', import.meta.url)
const encode = await loadEncoder(readFileSync(new URL('features.wasm', dist)))
const {normalizer} = JSON.parse(readFileSync(new URL('policy.json', dist), 'utf8'))
const game: Game = {human: 'W', rank: '1k', style: 'five', seed: 123, moves: [1, 0, 19, PASS],
  version: 'scratch-93756-v1', resigned: false}

test('untimed model input is padded from the left and uses the mover’s perspective', () => {
  const input = policyInput(game, replay(game), normalizer)
  assert.equal(input.rank, 15)
  assert.deepEqual(input.actions, [...Array(12).fill(-1), 1, 0, 19, PASS])
  assert.deepEqual(input.colors, [...Array(12).fill(0), 1, -1, 1, -1])
  assert.deepEqual(input.valid, [...Array(9).fill(1), ...Array(7).fill(0)])
  assert.equal(input.scalars[1], -6.5)
  assert.equal(input.scalars[4], 1)
  assert.equal(input.legal[0], true)
  const white: Game = {...game, moves: [1, 0, 19], human: 'B', rank: '12k'}
  const reply = policyInput(white, replay(white), normalizer)
  assert.equal(reply.rank, 4)
  assert.equal(reply.legal[0], false)
  assert.equal(reply.scalars[1], 6.5)
  assert.deepEqual(reply.colors.slice(-3), [-1, 1, -1])
})

test('search is bounded, legal, independent and uses the pre-pass board if scoring fails', () => {
  const state = replay(game)
  for (const invalid of [[], [1], [19, PASS], [60, 60], [-1], [1.5], [362], Array.from({length: 9}, (_, i) => 90 + i)]) {
    assert.throws(() => encode(game, state, invalid))
  }
  assert.throws(() => encode({...game, human: 'B'}, state, [PASS]))
  const [after, before] = encode(game, state, [60, PASS])
  assert.deepEqual(encode(game, state, [PASS, 60]), [before, after])
  assert.ok('turn' in after && 'turn' in before)
  assert.equal(after.turn, 'W')
  assert.equal(before.turn, 'B')
  assert.equal(after.spatial[22 * 60 + 2], 1)
  assert.equal(before.spatial[22 * 19 + 1], 1)
  assert.deepEqual(before.globals.slice(0, 2), [1, 0])
  assert.deepEqual(after.globals.slice(0, 2), [0, 1])
  assert.deepEqual(state, replay(game))
})

test('a certified second pass keeps its exact score and place in the shortlist', () => {
  const points = Array.from({length: PASS}, (_, i) => i)
  const black = points.slice(0, 181).filter(i => ![0, 2, 4].includes(i))
  const white = points.slice(181).reverse().filter(i => ![360, 358].includes(i))
  const end: Game = {...game, human: 'B', moves: [...black.flatMap((p, i) => [p, white[i]]), PASS]}
  const state = replay(end)
  const exact = {whiteLead: 5.5}
  assert.deepEqual(encode(end, state, [PASS]), [exact])
  const [other] = encode(end, state, [358])
  assert.deepEqual(encode(end, state, [PASS, 358]), [exact, other])
  assert.deepEqual(encode(end, state, [358, PASS]), [other, exact])
})

test('WebAssembly rows match the native V7 encoder byte for byte, including ko and pending limits', () => {
  // SHA-256 of concatenated float32 rows from the native helper at 1cf2839.
  function check(moves: number[], actions: number[], expected: string) {
    const record: Game = {...game, human: moves.length % 2 ? 'B' : 'W', moves}
    const state = replay(record)
    const hash = createHash('sha256')
    for (const row of encode(record, state, actions)) {
      assert.ok('turn' in row)
      hash.update(row.spatial).update(new Float32Array(row.globals))
    }
    assert.equal(hash.digest('hex'), expected)
    assert.equal(policyInput(record, state, normalizer).scalars[6], Number(state.cap !== null))
  }
  check([], [72, 300, 73, 60, 301, 53, 288, 54],
    '6f33581bdb53beaebafea53c2a86c0240e3fd5a34d323836252653577f48b06d')
  check(game.moves, [60, PASS], '254139afd1e782918ed34e49ff389ffc6cc59000847226c4e4d8534dd8067fea')
  check([41, 60, 79, 42, 59, 80, 300, 62, 61], [PASS, 320, 17, 16, 63],
    'f8f80bb95f8b9eac41b04c531162365815b1f2f26d82700c2a093706b7ac1a9f')
  check([41, 42, 49, 48, 59, 60, 67, 62, 69, 66, 79, 80, 87, 86, 174, 175, 192, 193, 212, 195, 360, 213,
    61, 68, 194, 60, 67, 193], [PASS, 100], '6b15af7fb72a238171a1622ea0b9c373077527cac0e50d20c385d7fc38a6dc7c')
  const points = Array.from({length: PASS}, (_, p) => p)
  const black = points.filter(p => p % 19 < 9 && !(p >= 19 && p < 114 && p % 19 >= 1 && p % 19 <= 6))
  const white = points.filter(p => p % 19 >= 9)
  const moves = [41, 60, 79, 42, 59, 80, PASS, 62, ...black.flatMap((b, i) => [61, PASS, b, 60, PASS, white[i]])]
  check(moves.slice(0, 800), [61, PASS, 360], '82d2822d5e0cfe1d230013a4255a3f813320b4bd949977b06540402ebb1653d3')
})
