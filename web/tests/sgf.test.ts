import assert from 'node:assert/strict'
import test from 'node:test'
import {PASS, type Game} from '../src/game.ts'
import {replay} from '../src/rules.ts'
import {exportSgf} from '../src/sgf.ts'

const game: Game = {
  human: 'B', version: 'scratch-93756-v1', rank: '6k', style: 'soft',
  seed: 4294967295, moves: [], resigned: false,
}
const policy = {checkpoint: 'checkpoint', sha256: 'policy', normalizerHash: 'normalizer'}
const lead = {model: 'model', sha256: 'lead'}

async function exported(changes: Partial<Game>) {
  const g = {...game, ...changes}
  const text = await exportSgf(g, replay(g), policy, lead)
  const record = JSON.parse(atob(text.match(/KGS\[([^\]]+)\]/)![1]))
  const envelope = JSON.parse(atob(text.match(/KGM\[([^\]]+)\]/)![1]))
  return {text, record, envelope}
}

test('live export keeps board coordinates, explicit passes and the full action record', async () => {
  const {text, record} = await exported({moves: [0, 342, 18, 360, PASS]})
  assert.match(text, /;B\[aa\];W\[as\];B\[sa\];W\[ss\];B\[\]\)\s*$/)
  assert.doesNotMatch(text, /RE\[/)
  assert.deepEqual(record.moves, [['B', 0], ['W', 342], ['B', 18], ['W', 360], ['B', PASS]])
  assert.deepEqual(record.ending, {status: 'playing', pending_cap: null, outcome: null})
})

test('export rejects a different move count, resignation or conflicting score evidence', async () => {
  const initial = replay(game)
  await assert.rejects(exportSgf({...game, moves: [0]}, initial, policy, lead), /replay/)
  await assert.rejects(exportSgf({...game, resigned: true}, initial, policy, lead), /replay/)
  const passed = {...game, moves: [PASS, PASS]}
  await assert.rejects(exportSgf(passed, {...replay(passed), payload: '{}'}, policy, lead), /evidence/)
})

test('the match envelope distinguishes direct play and every search recipe, including 12k', async () => {
  for (const [style, rank, search, recipe = 'e4-scratch-light-v1'] of [
    ['top', '6k', false], ['soft', '1k', false], ['search', '6k', true],
    ['search', '12k', false], ['five', '12k', true], ['eight', '1k', true],
    ['wide', '4k', true, 'e4-wide-locked-v1'], ['tuned', '4k', true, 'e4-step-tune-v1'],
  ] as const) {
    const {envelope} = await exported({human: 'W', style, rank})
    assert.deepEqual(envelope, {
      schema: 'match_sgf_v1', rules: 'kgs_japanese_certified_v1', context: 'untimed', candidate_color: 'W',
      metadata: {
        human: 'W', rank, style, version: game.version, seed: game.seed, backend: 'webgl2',
        checkpoint: 'checkpoint', weights: 'policy', normalizer: 'normalizer', search,
        ...(search || style === 'search' ? {recipe, lead_model: 'model', lead_weights: 'lead'} : {}),
      },
    })
  }
})

test('either player can resign without appending a move', async () => {
  for (const human of ['B', 'W'] as const) {
    const moves = human === 'B' ? [1, 0, 19, PASS] : [1, 0, 19]
    const {text, record} = await exported({human, moves, resigned: true})
    assert.ok(text.includes(human === 'B' ? 'RE[W+R]' : 'RE[B+R]'))
    assert.equal(text.match(/;[BW]\[/g)?.length, moves.length)
    assert.equal(record.ending.outcome.reason, 'explicit_resignation')
    assert.equal(record.ending.outcome.evidence, null)
  }
})

test('a repeated position truncates on the human turn without a score', async () => {
  const tripleKo = [41, 42, 49, 48, 59, 60, 67, 62, 69, 66, 79, 80, 87, 86, 174, 175,
    192, 193, 212, 195, 360, 213, 61, 68, 194, 60, 67, 193]
  for (const human of ['B', 'W'] as const) {
    const {text, record} = await exported({human, moves: human === 'B' ? tripleKo : [...tripleKo, PASS]})
    assert.doesNotMatch(text, /RE\[/)
    assert.deepEqual(record.ending, {status: 'truncated', pending_cap: 'recurrence', outcome: null})
  }
})

test('unsupported two-pass endings stay unresolved and bind to the original history', async () => {
  const {text, record} = await exported({moves: [PASS, PASS]})
  assert.doesNotMatch(text, /RE\[/)
  assert.equal(record.ending.status, 'unresolved')
  assert.deepEqual(JSON.parse(record.ending.outcome.evidence), {
    method: 'singleton_eyes_v1', reason: 'unsupported_position', payload: null, cost: null,
    snapshot: 'f07e87b3b31b865214758f31426145a238901bd616125eee1dee47372aad73f0',
  })
})

test('certified half-point wins carry the eye map and Python action-record digest', async () => {
  for (const [human, eyes, result, snapshot] of [
    ['B', 7, 'B+0.5', '243d73f9f2bd105c5b92eeb1cfb5fbc752a5fbab89f40f8c0d07f61c70abd158'],
    ['W', 6, 'W+0.5', '65f4063fd3cc9904a31027dcb4503766225542c67ac59fe9ad843d555374b8d8'],
  ] as const) {
    const territory = Array.from({length: eyes}, (_, i) => 2 * i)
    const moves = Array.from({length: PASS}, (_, i) => i).flatMap(i => territory.includes(i) ? [] : [i, PASS])
    const {text, record} = await exported({human, moves: [...moves, PASS]})
    assert.ok(text.includes(`RE[${result}]`))
    const evidence = JSON.parse(record.ending.outcome.evidence)
    assert.equal(evidence.snapshot, snapshot)
    assert.deepEqual(JSON.parse(evidence.payload).territory_black, territory)
  }
})
