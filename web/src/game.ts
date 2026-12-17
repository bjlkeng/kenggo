export type Color = 'B' | 'W'
export type Style = 'soft' | 'top'
export interface Settings {
  human: Color
  rank: string
  style: Style
}
export interface Game extends Settings {
  version: 'scratch-93756-v1'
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
  input?: Input
}
export interface Session extends Position {
  session: string
  previous: Frame[]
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

export function choose(logits: number[], game: Game) {
  const max = Math.max(...logits)
  if (logits.length !== PASS + 1 || !Number.isFinite(max)) throw Error('Invalid model output')
  const ply = game.moves.length
  if (game.style === 'top' || draw(game.seed, 2 * ply) >= 0.4) return logits.indexOf(max)
  const weights = logits.map(x => Math.exp(x - max))
  let cut = draw(game.seed, 2 * ply + 1) * weights.reduce((a, b) => a + b)
  for (let i = 0; i <= PASS; i++) {
    cut -= weights[i]
    if (cut < 0) return i
  }
  return logits.indexOf(max)
}
