import assert from 'node:assert/strict'
import test from 'node:test'
import {empty, PASS, type Game} from '../src/game.ts'
import {playerCard, profileKey, profileName, resolveProfile, spatialFeatures, type Profiles} from '../src/persona.ts'
import {replay} from '../src/rules.ts'
import {canRank} from '../src/rank.ts'
import {exportSgf} from '../src/sgf.ts'

const pilot = {id: '3'.repeat(64), ranks: {'6k': {B: {label: 'B', detail: 'test', weights: Array(144).fill(.1)}}}}
const persona = profileKey(pilot, '6k', 'B')
const game: Game = {human: 'B', version: 'scratch-93756-v1', rank: '6k', style: 'soft',
  seed: 735, moves: [71, 22], resigned: false, persona}

test('joint output saves require the matching 128-channel profile even for the zero row', async () => {
  const zero = {label: 'Default', detail: '', weights: Array(128).fill(0)}
  const joint = {id: '4'.repeat(64), joint: true, ranks: {'6k': {default: zero}}}
  const current: Game = {...game, version: 'joint-output-v1', persona: profileKey(joint, '6k', 'default')}
  const state = replay(current)
  assert.equal(resolveProfile(joint, current), zero)
  assert.throws(() => resolveProfile(pilot, current))
  assert.throws(() => resolveProfile(joint, game))
  assert.throws(() => resolveProfile(joint, {...current, version: game.version}))
  const {persona: _, ...missing} = current
  assert.throws(() => replay(missing))
  assert.throws(() => resolveProfile(joint, missing))
  assert.throws(() => resolveProfile(joint, {...missing, version: game.version}))
  assert.equal(canRank({...current, resigned: true}), false)
  const sgf = await exportSgf(current, state, {checkpoint: 'joint', sha256: 'weights', normalizerHash: 'n'},
    {model: 'test', sha256: 'l'})
  const {metadata} = JSON.parse(atob(sgf.match(/KGM\[([^\]]+)\]/)![1]))
  assert.equal(metadata.version, current.version)
  assert.equal(metadata.checkpoint, 'joint')
  assert.equal(metadata.persona, current.persona)
  zero.weights.push(1)
  assert.throws(() => resolveProfile(joint, current))
})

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

test('a named trial uses its saved mixture and cannot migrate between profiles', async () => {
  const trial = [50, 460, 373, 117]
  const card = {name: 'Bea', tag: '', star: 52, komoku: 37, opening: '', details: [], traits: [], trial}
  const entry = {label: 'B', detail: '', weights: Array(128).fill(0), card}
  const joint = {id: '4'.repeat(64), joint: true, ranks: {'6k': {B: entry, C: {...entry, card: undefined}}}}
  const current: Game = {...game, version: 'joint-output-v1', persona: profileKey(joint, '6k', 'B'),
    style: 'trial', trial}
  const saved = structuredClone(current)
  const state = replay(saved)
  assert.equal(profileName(saved, joint), 'Bea')
  assert.equal(resolveProfile(joint, saved), entry)
  assert.throws(() => replay({...game, style: 'trial', trial}))
  assert.throws(() => replay({...saved, style: 'tuned'}))
  assert.throws(() => replay({...saved, trial: [1, 1, 1, 1]}))
  assert.throws(() => resolveProfile(joint, {...saved, trial: [0, 0, 0, 1000]}))
  assert.throws(() => resolveProfile(joint, {...saved, persona: profileKey(joint, '6k', 'C')}))
  const sgf = await exportSgf(saved, state, {checkpoint: 'joint', sha256: 'weights', normalizerHash: 'n'},
    {model: 'test', sha256: 'l'})
  const {metadata} = JSON.parse(atob(sgf.match(/KGM\[([^\]]+)\]/)![1]))
  assert.equal(metadata.recipe, 'e3-persona-calibration-v1')
  assert.deepEqual(metadata.mixture_per_thousand, trial)
  assert.equal(metadata.persona, saved.persona)
  const {component} = await import('../src/game.ts')
  const picks = (settings: number[]) => Array.from({length: 4096}, (_, seed) =>
    component({...saved, seed, trial: settings}))
  assert.deepEqual(new Set(picks([0, 0, 1000, 0])), new Set([5]))
  assert.deepEqual(picks(trial), picks(saved.trial!))
  assert.notDeepEqual(picks(trial), picks([50, 520, 313, 117]))
})

test('a player mix is bound to the named opponent and separate from its old trial', async () => {
  const matched = [445, 555, 0, 0], trial = [160, 814, 26, 0]
  const card = {name: 'Al', tag: '', star: 40, komoku: 30, opening: '', details: [], traits: [], trial, matched}
  const entry = {label: 'A', detail: '', weights: Array(128).fill(0), card}
  const joint = {id: '5'.repeat(64), joint: true, ranks: {'11k': {A: entry, default: {...entry, card: undefined}}}}
  const current: Game = {...game, version: 'joint-output-v1', persona: profileKey(joint, '11k', 'A'),
    rank: '11k', style: 'matched', trial: matched}
  const saved = structuredClone(current)
  const state = replay(saved)
  assert.equal(resolveProfile(joint, saved), entry)
  assert.equal(resolveProfile(joint, {...saved, style: 'trial', trial}), entry)
  assert.throws(() => resolveProfile(joint, {...saved, trial}))
  assert.throws(() => resolveProfile(joint, {...saved, persona: profileKey(joint, '11k', 'default')}))
  assert.throws(() => replay({...game, style: 'matched', trial: matched}))
  assert.throws(() => replay({...saved, trial: [-1, 1001, 0, 0]}))
  assert.equal(canRank({...saved, resigned: true}), false)
  const sgf = await exportSgf(saved, state, {checkpoint: 'joint', sha256: 'weights', normalizerHash: 'n'},
    {model: 'test', sha256: 'l'})
  const {metadata} = JSON.parse(atob(sgf.match(/KGM\[([^\]]+)\]/)![1]))
  assert.equal(metadata.recipe, 'e3-persona-refine-v2')
  assert.equal(metadata.search, false)
  assert.deepEqual(metadata.mixture_per_thousand, matched)
  const {component} = await import('../src/game.ts')
  const picks = (g: Game) => Array.from({length: 512}, (_, seed) => component({...g, seed}))
  assert.deepEqual(new Set(picks(saved)), new Set(['raw', 'top']))
  assert.deepEqual(picks(saved), picks({...saved, style: 'trial'}))
  const upgraded: Profiles = structuredClone(joint)
  const newMix = [445, 505, 50, 0]
  const next = {...saved, trial: newMix}
  upgraded.ranks['11k'].A.card = {...card, matched: newMix,
    previous: {matched, check: {inside: true, source: 'Original check'}}}
  for (const g of [saved, next]) {
    resolveProfile(upgraded, g)
    assert.deepEqual(playerCard(g, upgraded)?.matched, g.trial)
    const file = await exportSgf(g, replay(g), {checkpoint: 'joint', sha256: 'weights', normalizerHash: 'n'},
      {model: 'test', sha256: 'l'}, upgraded)
    const {metadata} = JSON.parse(atob(file.match(/KGM\[([^\]]+)\]/)![1]))
    assert.equal(metadata.recipe, g === next ? 'e3-persona-field-v3' : 'e3-persona-refine-v2')
    assert.deepEqual(metadata.mixture_per_thousand, g.trial)
  }
  assert.equal(playerCard(saved, upgraded)?.check?.source, 'Original check')
  assert.deepEqual(picks(saved), picks(current))
  assert.throws(() => resolveProfile(upgraded, {...next, trial: [440, 510, 50, 0]}))
  assert.throws(() => resolveProfile(upgraded, {...saved, style: 'trial'}))
})

test('three generations keep their own player checks when a mix is used again', async () => {
  const old = [100,800,100,0], recent = [100,720,180,0]
  const card = {name: 'Jasper', tag: '', star: 40, komoku: 30, opening: '', details: [], traits: [],
    matched: old, check: {inside: true, source: 'New'},
    priorMix: {matched: recent, check: {inside: true, source: 'Recent'},
      previous: {matched: old, check: {inside: true, source: 'Original'}}}}
  const profile = {label: 'J', detail: '', weights: Array(128).fill(0), card}
  const profiles = {id: '4'.repeat(64), joint: true, ranks: {'12k': {J: profile}}}
  const saved: Game = {...game, version: 'joint-output-v1', rank: '12k', persona: profileKey(profiles, '12k', 'J'),
    style: 'matched', trial: old}
  const fresh: Game = {...saved, mixVersion: 4}
  for (const [g, source, recipe] of [
    [saved, 'Original', 'e3-persona-refine-v2'],
    [{...saved, trial: recent}, 'Recent', 'e3-persona-field-v3'],
    [fresh, 'New', 'e3-persona-center-v4'],
  ] as const) {
    assert.equal(resolveProfile(profiles, g), profile)
    assert.equal(playerCard(g, profiles)?.check?.source, source)
    const file = await exportSgf(g, replay(g), {checkpoint: 'joint', sha256: 'weights', normalizerHash: 'n'},
      {model: 'test', sha256: 'l'}, profiles)
    const {metadata} = JSON.parse(atob(file.match(/KGM\[([^\]]+)\]/)![1]))
    assert.equal(metadata.recipe, recipe)
    assert.deepEqual(metadata.mixture_per_thousand, g.trial)
  }
  assert.throws(() => resolveProfile(profiles, {...fresh, trial: recent}))
  assert.throws(() => replay({...fresh, style: 'trial'}))
  assert.throws(() => replay({...fresh, mixVersion: 5} as unknown as Game))
  assert.throws(() => resolveProfile({...profiles, ranks: {'12k': {J: {...profile,
    card: {...card, priorMix: undefined}}}}}, fresh))
})
