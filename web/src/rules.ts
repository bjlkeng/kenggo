import {empty, other, PASS, personalStyle, recipe, styleName, type Color, type Frame, type Game, type Position} from './game.ts'

export interface LocalState extends Position {
  previous: Frame[]
  ko: number | null
  legal: boolean[]
  payload: string | null
}

const actionLimit = 800
const adjacent = Array.from({length: PASS}, (_, p) =>
  [p - 19, p + 19, p % 19 ? p - 1 : -1, p % 19 < 18 ? p + 1 : -1].filter(n => n >= 0 && n < PASS))

function validate(game: Game) {
  const profile = game && Object.hasOwn(game, 'persona')
  const trial = game && personalStyle(game.style)
  const revised = game && Object.hasOwn(game, 'mixVersion')
  if (!game || Object.keys(game).length !== (profile ? 8 : 7) + Number(trial) + Number(revised) ||
      (revised && (game.style !== 'matched' || game.mixVersion !== 4)) ||
      trial !== Object.hasOwn(game, 'trial') || (trial && game.version !== 'joint-output-v1') ||
      (game.version !== 'scratch-93756-v1' && !(profile && game.version === 'joint-output-v1')) ||
      (profile && (typeof game.persona !== 'string' ||
        !/^[a-f0-9]{64}\/(?:[1-9]|1[0-2])k\/(?:[A-J]|default)$/.test(game.persona) ||
        game.persona.split('/')[1] !== game.rank)) ||
      (game.human !== 'B' && game.human !== 'W') ||
      typeof game.rank !== 'string' || !/^([1-9]|1[0-2])k$/.test(game.rank) ||
      typeof game.style !== 'string' || !Object.hasOwn(styleName, game.style) ||
      !Number.isInteger(game.seed) || game.seed < 0 || game.seed >= 2 ** 32 ||
      typeof game.resigned !== 'boolean' || !Array.isArray(game.moves) || game.moves.length > actionLimit + 1) {
    throw Error('Invalid saved game.')
  }
  if (trial) recipe(game.style, game.rank, game.trial)
}

function chain(board: string[], start: number) {
  const stones = new Set([start])
  const liberties = new Set<number>()
  for (const p of stones) {
    for (const n of adjacent[p]) {
      if (board[n] === '.') liberties.add(n)
      else if (board[n] === board[p]) stones.add(n)
    }
  }
  return {stones, liberties}
}

function place(board: string[], turn: Color, ko: number | null, p: number) {
  if (board[p] !== '.' || p === ko) return null
  board[p] = turn
  const taken: number[] = []
  for (const n of adjacent[p]) {
    if (board[n] !== other(turn)) continue
    const enemy = chain(board, n)
    if (enemy.liberties.size) continue
    for (const stone of enemy.stones) {
      board[stone] = '.'
      taken.push(stone)
    }
  }
  const own = chain(board, p)
  if (!own.liberties.size) return null
  const simpleKo = taken.length === 1 && own.stones.size === 1 && own.liberties.size === 1
  return {captures: taken.length, ko: simpleKo ? taken[0] : null}
}

function singletonEyes(board: string[], captures: Frame['captures']) {
  const alive: number[][] = []
  const seen = new Set<number>()
  const territory: Record<Color, number[]> = {B: [], W: []}
  const ascending = (a: number, b: number) => a - b
  for (let p = 0; p < PASS; p++) {
    if (board[p] === '.' || seen.has(p)) continue
    const {stones, liberties} = chain(board, p)
    if (liberties.size < 2) return null
    for (const eye of liberties) {
      if (!adjacent[eye].every(n => stones.has(n))) return null
      territory[board[p] as Color].push(eye)
    }
    stones.forEach(s => seen.add(s))
    alive.push([...stones].sort(ascending))
  }
  const {B, W} = territory
  if (seen.size + B.length + W.length !== PASS) return null
  const score = 2 * (W.length + captures.W - B.length - captures.B) + 13
  const payload = JSON.stringify({alive, dead: [], neutral: [], seki: [],
    territory_black: B.sort(ascending), territory_white: W.sort(ascending)})
  return {score, payload}
}

export function replay(game: Game): LocalState {
  validate(game)
  const previous: Frame[] = []
  const board = [...empty.board]
  let frame: Frame = {...empty, captures: {...empty.captures}}
  const segment = new Set([frame.board + frame.turn])
  let ko: number | null = null
  let cap: string | null = null
  let status: Position['status'] = 'playing'
  let outcome: Position['outcome'] = null
  let payload: string | null = null

  for (const [i, action] of game.moves.entries()) {
    if (status !== 'playing') throw Error('Cannot play after the game has ended.')
    if (!Number.isInteger(action) || action < 0 || action > PASS) throw Error('Invalid move.')
    previous.push(frame)
    const {turn} = frame
    const captures = {...frame.captures}
    if (action === PASS) {
      ko = null
      segment.clear()
    } else {
      const move = place(board, turn, ko, action)
      if (!move) throw Error('Illegal move ' + (i + 1) + '.')
      captures[turn] += move.captures
      ko = move.ko
    }
    frame = {board: board.join(''), turn: other(turn), captures}
    const key = frame.board + frame.turn
    if (segment.has(key)) cap ??= 'recurrence'
    segment.add(key)
    if (i + 1 >= actionLimit) cap ??= 'action_limit'
    if (action === PASS && game.moves[i - 1] === PASS) {
      const decision = singletonEyes(board, captures)
      if (decision) {
        status = 'resolved'
        outcome = {kind: 'score', winner: decision.score > 0 ? 'W' : 'B', white_minus_black_halfpoints: decision.score}
        payload = decision.payload
      } else {
        status = 'unresolved'
        outcome = {kind: 'unresolved', winner: null, white_minus_black_halfpoints: null}
      }
    } else if (cap && frame.turn === game.human) status = 'truncated'
  }

  if (game.resigned) {
    if (status !== 'playing' || frame.turn !== game.human) throw Error('Cannot resign on this turn.')
    status = 'resolved'
    outcome = {kind: 'resignation', winner: other(game.human), white_minus_black_halfpoints: null}
  }
  const legal = Array.from({length: PASS + 1}, (_, p) =>
    status === 'playing' && (p === PASS || place(board.slice(), frame.turn, ko, p) !== null))
  return {frame, previous, ply: previous.length, status, cap, outcome, ko, legal, payload}
}
