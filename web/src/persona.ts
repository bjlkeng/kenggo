import {personalStyle, type Frame, type Game} from './game.ts'

export interface PlayerCard {
  name: string
  tag: string
  opening: string
  star: number
  komoku: number
  details: string[]
  traits: {label: string, value: number, peer: number}[]
  games?: number
  scores?: {label: string, n: number, low: number, high: number, interval: number[]}[]
  trial?: number[]
  matched?: number[]
  check?: {source: string, inside: boolean, field?: {low: number, high: number, n: number, interval?: number[]}}
  previous?: Pick<PlayerCard, 'matched' | 'scores' | 'check'>
  priorMix?: Pick<PlayerCard, 'matched' | 'scores' | 'check' | 'previous'>
}

export interface Profile {
  label: string
  detail: string
  weights: number[]
  card?: PlayerCard
}

export interface Profiles {
  id: string
  anonymous?: boolean
  joint?: boolean
  ranks: Record<string, Record<string, Profile>>
}

export function profileKey(profiles: Profiles, rank: string, code: string) {
  return [profiles.id, rank, code].join('/')
}

export function resolveProfile(profiles: Profiles | undefined, game: Game) {
  const joint = game.version === 'joint-output-v1'
  if (joint !== !!profiles?.joint || (joint && !game.persona)) {
    throw Error('This saved game needs its original move model.')
  }
  if (!game.persona) return
  const code = game.persona.split('/')[2]
  const profile = profiles?.ranks[game.rank]?.[code]
  if (!profiles || game.persona !== profileKey(profiles, game.rank, code) ||
      !profile || profile.weights?.length !== (joint ? 128 : 144) || !profile.weights.every(Number.isFinite)) {
    throw Error('This saved game needs its original personality model.')
  }
  if (personalStyle(game.style)) {
    const weights = playerCard(game, profiles)?.[game.style]
    if (!weights || JSON.stringify(game.trial) !== JSON.stringify(weights)) {
      throw Error('This game needs its original player settings.')
    }
  }
  return profile
}

export function playerCard(game: Game, profiles?: Profiles) {
  if (!profiles?.joint || game.version !== 'joint-output-v1' || !game.persona) return
  const [id, rank, code] = game.persona.split('/')
  if (id !== profiles.id || rank !== game.rank) return
  let card = profiles.ranks[rank]?.[code]?.card
  if (game.style !== 'matched') return card
  if (game.mixVersion === 4) return card?.priorMix ? card : undefined
  if (card?.priorMix) card = {...card, ...card.priorMix, priorMix: undefined}
  if (card?.previous?.matched &&
      JSON.stringify(card.previous.matched) === JSON.stringify(game.trial)) {
    return {...card, ...card.previous, previous: undefined}
  }
  return card
}

export function profileName(game: Game, profiles?: Profiles) {
  const code = game.persona?.split('/')[2]
  return playerCard(game, profiles)?.name ?? (code === 'default' ? 'Default' : code ? 'Profile ' + code : 'Original')
}

// Same 14 board features as geometry() in tools/persona_policy.py.
// The two other coefficients scale the base logits and adjust pass.
export function spatialFeatures(frame: Frame, ply: number, last: number | undefined) {
  const points = new Float32Array(362 * 14)
  for (let p = 0; p < 361; p++) {
    const r = Math.floor(p / 19), c = p % 19
    const h = 10 - Math.abs(r - 9), w = 10 - Math.abs(c - 9)
    const x = Math.min(h, w), y = Math.max(h, w)
    const d = last === undefined || last < 0 || last === 361 ? NaN :
      Math.max(Math.abs(r - Math.floor(last / 19)), Math.abs(c - last % 19))
    const neighbors = [p - 19, p + 19, c ? p - 1 : -1, c < 18 ? p + 1 : -1]
    const adjacent = neighbors.map(i => frame.board[i])
    const flags = [
      ply < 20 && x === 4 && y === 4, ply < 20 && x === 3 && y === 4,
      ply < 20 && x === 3 && y === 3, ply < 20 && x === 3 && y === 5,
      ply < 20 && x === 4 && y === 5, ply < 20 && y <= 6,
      ply < 60 && x <= 3, ply < 60 && x >= 5, d >= 7, d <= 2,
      adjacent.includes(frame.turn === 'B' ? 'W' : 'B'), adjacent.includes(frame.turn),
      x <= 2, x >= 5,
    ]
    flags.forEach((flag, j) => {points[14 * p + j] = Number(flag)})
  }
  return points
}
