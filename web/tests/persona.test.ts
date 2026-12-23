import assert from 'node:assert/strict'
import test from 'node:test'
import {empty, PASS, type Game} from '../src/game.ts'
import {profileKey, profileName, resolveProfile, spatialFeatures} from '../src/persona.ts'
import {replay} from '../src/rules.ts'
import {canRank} from '../src/rank.ts'
import {exportSgf} from '../src/sgf.ts'

const pilot = {id: '3'.repeat(64), ranks: {'6k': {B: {label: 'B', detail: 'test', weights: Array(144).fill(.1)}}}}
const persona = profileKey(pilot, '6k', 'B')
const game: Game = {human: 'B', version: 'scratch-93756-v1', rank: '6k', style: 'soft',
  seed: 735, moves: [71, 22], resigned: false, persona}

test('a profile survives replay and export and stays out of rank estimates', async () => {
  const restored = JSON.parse(JSON.stringify(game))
  const state = replay(restored)
  assert.equal(profileName(restored), 'Profile B')
  assert.equal(resolveProfile(pilot, restored), pilot.ranks['6k'].B)
  const sgf = await exportSgf(restored, state, {checkpoint: 'test', sha256: 'p', normalizerHash: 'n'},
    {model: 'test', sha256: 'l'})
  const envelope = JSON.parse(atob(sgf.match(/KGM\[([^\]]+)\]/)![1]))
  assert.equal(envelope.metadata.persona, persona)
  assert.equal(canRank({...restored, resigned: true}), false)
  assert.equal(canRank({...restored, moves: [PASS, PASS]}), false)
  assert.throws(() => replay({...game, rank: '7k'}))
  assert.throws(() => replay({...game, persona: ''}))
  assert.throws(() => resolveProfile(undefined, game))
  assert.throws(() => resolveProfile({...pilot, id: '0'.repeat(64)}, game))
  assert.throws(() => resolveProfile(pilot, {...game, persona: profileKey(pilot, '6k', 'A')}))
})

test('opening, contact and tenuki features use pre-move information', () => {
  const star = 3 * 19 + 3
  const features = spatialFeatures(empty, 0, -1)
  assert.deepEqual([...features.slice(star * 14, (star + 1) * 14)], [1,0,0,0,0,1,0,0,0,0,0,0,0,0])
  assert.deepEqual([...features.slice(361 * 14)], Array(14).fill(0))
  const stones = {...empty, board: 'WB' + '.'.repeat(359)}
  const next = spatialFeatures(stones, 20, 0)
  assert.equal(next[star * 14], 0)
  assert.equal(next[19 * 14 + 10], 1)
  assert.equal(next[20 * 14 + 11], 1)
  assert.equal(next[360 * 14 + 8], 1)
  assert.equal(spatialFeatures(stones, 90, PASS)[360 * 14 + 8], 0)
})
