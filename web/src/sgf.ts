import {PASS, personalStyle, recipe, type Color, type Game} from './game.ts'
import {playerCard, type Profiles} from './persona.ts'
import type {LocalState} from './rules.ts'

const rules = 'kgs_japanese_certified_v1'
const method = 'singleton_eyes_v1'
const searchRecipe = {
  matched: 'e3-persona-refine-v2',
  tuned: 'e4-step-tune-v1', wide: 'e4-wide-locked-v1', trial: 'e3-persona-calibration-v1',
  search: 'e4-scratch-light-v1', five: 'e4-scratch-light-v1', eight: 'e4-scratch-light-v1',
}
const utf8 = new TextEncoder()

// Python hashes the sorted, compact action record before the ending is attached.
function canonical(value: unknown) {
  return JSON.stringify(value, (_, item) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return item
    return Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]]))
  })
}

function encode(value: unknown) {
  return btoa(String.fromCharCode(...utf8.encode(canonical(value))))
}

async function outcomeRecord({outcome, payload}: LocalState, actions: unknown) {
  if (!outcome) return null
  if (outcome.kind === 'resignation') return {...outcome, reason: 'explicit_resignation', evidence: null}
  const scored = outcome.kind === 'score'
  if (scored !== (payload !== null)) throw Error('Inconsistent scoring evidence.')
  const digest = await crypto.subtle.digest('SHA-256', utf8.encode(canonical(actions)))
  const snapshot = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('')
  const reason = scored ? 'exact_score' : 'unsupported_position'
  const evidence = canonical({method, reason, snapshot, payload, cost: null})
  return {...outcome, reason: scored ? method : reason, evidence}
}

function point(action: number) {
  return action === PASS ? '' : String.fromCharCode(97 + action % 19, 97 + Math.floor(action / 19))
}

export async function exportSgf(
  game: Game, state: LocalState,
  policy: {checkpoint: string, sha256: string, normalizerHash: string},
  lead: {model: string, sha256: string},
  profiles?: Profiles,
): Promise<string> {
  const {human, rank, style, seed, version} = game
  if (state.ply !== game.moves.length || game.resigned !== (state.outcome?.kind === 'resignation')) {
    throw Error('The replay does not match this game.')
  }
  const moves = game.moves.map((action, i): [Color, number] => [i % 2 ? 'W' : 'B', action])
  const actions = {
    rules, origin: 'empty', candidate_color: human, moves,
    initial: {board: Array(19).fill('.'.repeat(19)), to_play: 'B', captured_black: 0, captured_white: 0},
  }
  const outcome = await outcomeRecord(state, actions)
  const ending = {status: state.status, pending_cap: state.cap, outcome}
  const [, , five, eight] = recipe(style, rank, game.trial)
  const metadata = {
    human, rank, style, seed, version, checkpoint: policy.checkpoint, weights: policy.sha256,
    ...(game.persona ? {persona: game.persona} : {}),
    ...(personalStyle(style) ? {mixture_per_thousand: game.trial} : {}),
    normalizer: policy.normalizerHash, backend: 'webgl2', search: five + eight > 0,
    ...(style === 'soft' || style === 'top' ? {} : {
      recipe: game.mixVersion === 4 ? 'e3-persona-center-v4' :
        style === 'matched' && playerCard(game, profiles)?.previous ? 'e3-persona-field-v3' : searchRecipe[style],
      lead_model: lead.model, lead_weights: lead.sha256,
    }),
  }
  const envelope = {schema: 'match_sgf_v1', rules, context: 'untimed', candidate_color: human, metadata}
  let result = ''
  if (outcome?.winner) {
    const by = outcome.kind === 'resignation' ? 'R' : Math.abs(outcome.white_minus_black_halfpoints!) / 2
    result = `RE[${outcome.winner}+${by}]`
  }
  const nodes = moves.map(([color, action]) => `;${color}[${point(action)}]`).join('')
  return `(;FF[4]AP[kenggo:match_v1]CA[UTF-8]GM[1]\nKGM[${encode(envelope)}]\n` +
    `KGS[${encode({...actions, ending})}]\nKM[6.5]${result}RU[Japanese]SZ[19]${nodes})\n`
}
