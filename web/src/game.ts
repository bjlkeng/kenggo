import wide from './wide.json' with {type: 'json'}
import recipes from './recipes.json' with {type: 'json'}

export type Color = 'B' | 'W'
export const defaultStyle = 'tuned'
export const styleName = {
  soft: 'Varied', top: 'Top move', tuned: 'Calibrated search', trial: 'Player trial', wide: 'Previous by level',
  matched: 'Player mix',
  search: 'Original by level', five: 'Search 5', eight: 'Search 8',
}
export type Style = keyof typeof styleName
export function personalStyle(style: Style): style is 'trial' | 'matched' {
  return style === 'trial' || style === 'matched'
}

export interface Settings {
  persona?: string
  // Both versions keep the exact player mixture in the original save field.
  trial?: number[]
  mixVersion?: 4
  human: Color
  rank: string
  style: Style
}
export interface Game extends Settings {
  version: 'scratch-93756-v1' | 'joint-output-v1'
  seed: number
  moves: number[]
  resigned: boolean
}
export interface Frame {
  board: string
  turn: Color
  captures: Record<Color, number>
}
export interface Input {
  ko: number | null
  legal: boolean[]
  rank: number
  scalars: number[]
  valid: number[]
  actions: number[]
  colors: number[]
}
export interface Position {
  frame: Frame
  ply: number
  status: 'playing' | 'resolved' | 'unresolved' | 'truncated'
  cap: string | null
  outcome: null | {
    winner: Color | null
    kind: 'score' | 'resignation' | 'unresolved'
    white_minus_black_halfpoints: number | null
  }
}

export const PASS = 361
export const letters = 'ABCDEFGHJKLMNOPQRST'
export const colorName = { B: 'Black', W: 'White' }
export const other = (color: Color): Color => color === 'B' ? 'W' : 'B'
export const notation = (a: number) => a === PASS ? 'Pass' : letters[a % 19] + (19 - Math.floor(a / 19))
export const empty: Frame = {board: '.'.repeat(PASS), turn: 'B', captures: {B: 0, W: 0}}

export function result(position: Position) {
  if (position.status === 'truncated') return position.cap === 'recurrence' ? 'Repeated position' : 'Move limit'
  if (position.status === 'unresolved') return 'Two passes'
  const end = position.outcome
  if (!end?.winner) return 'In progress'
  const by = end.kind === 'resignation' ? 'resignation' : Math.abs(end.white_minus_black_halfpoints!) / 2
  return colorName[end.winner] + ' wins by ' + by
}

// Two draws per ply from Mulberry32. Undo and resume reuse the original draws.
function draw(seed: number, index: number) {
  let t = seed + Math.imul(index + 1, 0x6D2B79F5)
  t = Math.imul(t ^ t >>> 15, t | 1)
  t ^= t + Math.imul(t ^ t >>> 7, t | 61)
  return ((t ^ t >>> 14) >>> 0) / 4294967296
}

// Weights per thousand for raw, greedy, direct5 and direct8, in that order.
const tuned = {...wide, '4k': [60, 410, 180, 350]}

export function recipe(style: Style, rank: string, trial?: number[]) {
  if (personalStyle(style)) {
    if (!Array.isArray(trial) || trial.length !== 4 || !Array.from(trial).every(x => Number.isInteger(x) && x >= 0)
        || trial.reduce((sum, x) => sum + x, 0) !== 1000) throw Error('Invalid player mix.')
    return trial
  }
  if (style === 'tuned') return tuned[rank as keyof typeof tuned]
  if (style === 'wide') return wide[rank as keyof typeof wide]
  return recipes[style === 'search' ? rank as keyof typeof recipes : style]
}

export function styleDetail(style: Style, rank: string, trial?: number[]) {
  const weights = recipe(style, rank, trial)
  if (!Array.isArray(weights)) return 'Settings unavailable'
  const [sample, , five, eight] = weights
  if (style === 'top') return 'Always plays the most likely move'
  if (style === 'soft') return `Samples on ${sample / 10}% of turns`
  if (style === 'matched') return `Samples ${sample / 10}% · Top move ${weights[1] / 10}% · Search ${(five + eight) / 10}%`
  return `Searches on ${(five + eight) / 10}% of turns`
}

export function component(game: Game) {
  const [raw, greedy, five] = recipe(game.style, game.rank, game.trial)
  const pick = draw(game.seed, 2 * game.moves.length) * 1000
  if (pick < raw) return 'raw'
  if (pick < raw + greedy) return 'top'
  return pick < raw + greedy + five ? 5 : 8
}

export function choose(logits: number[], game: Game): number | number[] {
  const max = Math.max(...logits)
  if (logits.length !== PASS + 1 || !Number.isFinite(max)) throw Error('Invalid model output')
  const mode = component(game)
  if (mode === 'top') return logits.indexOf(max)
  if (mode !== 'raw') {
    return logits.flatMap((x, i) => Number.isFinite(x) ? [i] : [])
      .sort((a, b) => logits[b] - logits[a] || a - b).slice(0, mode)
  }
  const weights = logits.map(x => Math.exp(x - max))
  let cut = draw(game.seed, 2 * game.moves.length + 1) * weights.reduce((a, b) => a + b)
  for (let i = 0; i <= PASS; i++) {
    cut -= weights[i]
    if (cut < 0) return i
  }
  return logits.indexOf(max)
}

export function bestLead(turn: Color, actions: number[], whiteLeads: number[]) {
  if (!actions.length || actions.length !== whiteLeads.length || !whiteLeads.every(Number.isFinite)) {
    throw Error('Invalid search scores.')
  }
  const best = turn === 'W' ? Math.max(...whiteLeads) : Math.min(...whiteLeads)
  return actions[whiteLeads.indexOf(best)]
}
