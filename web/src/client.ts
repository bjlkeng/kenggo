import {createStore, get, update, values} from 'idb-keyval'
import {bestLead, choose, result, type Color, type Game, type Position, type Session, type Settings} from './game.ts'
import type {Leaf} from './lead.ts'
import type {Marks, SavedMarks} from './count.ts'

const store = createStore('kenggo', 'games')
export interface ScoredWin {
  winner: Color
  margin: number
}
export interface Saved {
  id: string
  updated: number
  rev: number
  game: Game
  board: string
  summary: string
  marks?: SavedMarks
  rankResult?: {winner: Color, source: 'official' | 'manual', margin?: number} | null
}
export interface Match {
  saved: Saved
  state: Session
}

export const history = () => values<Saved>(store).then(xs => xs.sort((a, b) => b.updated - a.updated))
export function forget(target: Saved | Saved[]) {
  const all = Array.isArray(target)
  const expected = new Map((all ? target : [target]).map(g => [g.id, g.rev]))
  return store('readwrite', games => new Promise<void>((resolve, reject) => {
    const req = games.getAll(all ? undefined : target.id)
    req.onsuccess = () => {
      const current: Saved[] = req.result
      if (current.length !== expected.size || current.some(g => expected.get(g.id) !== g.rev)) {
        reject(Error('History changed in another tab. Nothing was deleted. Check the updated list and try again.'))
      } else if (all) games.clear()
      else games.delete(target.id)
    }
    games.transaction.oncomplete = () => resolve()
    games.transaction.onabort = () => reject(Error('Unable to delete saved games.'))
  }))
}

async function save(id: string, rev: number, game: Game, state: Session, marks?: Marks, manual?: ScoredWin) {
  const points = state.outcome?.white_minus_black_halfpoints
  const saved: Saved = {
    id, rev: rev + 1, game, updated: Date.now(), board: state.frame.board, summary: result(state), marks,
    rankResult: state.status === 'resolved' && state.outcome?.winner
      ? {winner: state.outcome.winner, source: 'official', margin: points == null ? undefined : Math.abs(points) / 2}
      : state.status === 'unresolved' && manual ? {...manual, source: 'manual'} : null,
  }
  await update<Saved>(id, old => {
    if (old?.rev !== (rev || undefined)) throw Error('Game changed in another tab. Reload to continue.')
    return saved
  }, store)
  return {state, saved}
}

export function saveCount({saved, state}: Match, marks: Marks, manual?: ScoredWin) {
  return save(saved.id, saved.rev, saved.game, state, marks, manual)
}

async function post(path: string, body: unknown) {
  const response = await fetch('/api/' + path, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    signal: AbortSignal.timeout(20000),
  })
  if (response.status === 410) throw Error('Session expired. Reload to resume your saved game.')
  if (!response.ok) throw Error('Could not verify the position. Reload your saved game.')
  return response
}

const open = async (game: Game): Promise<Session> => (await post('open', game)).json()

export async function start(settings: Settings, first?: number) {
  const game: Game = {
    ...settings, version: 'scratch-93756-v1', seed: crypto.getRandomValues(new Uint32Array(1))[0],
    moves: first === undefined ? [] : [first], resigned: false,
  }
  return save(crypto.randomUUID(), 0, game, await open(game))
}

export async function resume(id: string): Promise<Match> {
  const saved = await get<Saved>(id, store)
  if (!saved) throw Error('This game is not in this browser’s history.')
  return {saved, state: await open(saved.game)}
}

export async function play({saved, state}: Match, action: number | 'resign' | 'undo') {
  const game = {...saved.game}
  if (action === 'undo') {
    game.moves = game.moves.slice(0, -2)
    return save(saved.id, saved.rev, game, await open(game))
  }
  const reply: Position = await (await post('move', {
    session: state.session, ply: state.ply, color: state.frame.turn, action,
  })).json()
  if (action === 'resign') game.resigned = true
  else game.moves = [...game.moves, action]
  const previous = game.resigned ? state.previous : [...state.previous, state.frame]
  return save(saved.id, saved.rev, game, {...reply, session: state.session, previous})
}

export async function download(game: Game) {
  const url = URL.createObjectURL(await (await post('sgf', game)).blob())
  const link = document.createElement('a')
  link.href = url
  link.download = 'KengGo-' + game.rank + '-' + game.seed + '.sgf'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}

const worker = new Worker(new URL('./policy.worker.ts', import.meta.url), {type: 'module'})
let sequence = 0

interface Outputs {renderer: string, logits: number[], leads: number[]}

function infer<K extends keyof Outputs>(field: K, data?: Pick<Session, 'frame' | 'input'> | {leaves: Leaf[]}) {
  return new Promise<Outputs[K]>((resolve, reject) => {
    const id = ++sequence
    const timer = setTimeout(() => fail('GPU timed out. Reload to try again.'), 90000)
    function cleanup() {
      clearTimeout(timer)
      worker.removeEventListener('message', receive)
      worker.removeEventListener('error', failed)
    }
    function fail(message: string) {
      cleanup()
      reject(Error(message))
    }
    function receive({data}: MessageEvent) {
      if (data.id !== id) return
      cleanup()
      if (data.error) reject(Error(data.error))
      else resolve(data[field])
    }
    function failed() {
      fail('Could not run WebGL. Try a browser with GPU acceleration enabled.')
    }
    worker.addEventListener('message', receive)
    worker.addEventListener('error', failed)
    worker.postMessage({id, ...data})
  })
}

export const ready = () => infer('renderer')
export async function reply(match: Match) {
  const {state, saved} = match
  const logits = await infer('logits', {frame: state.frame, input: state.input})
  const choice = choose(logits, saved.game)
  let move
  if (Array.isArray(choice)) {
    const {session, ply, frame: {turn}} = state
    const leaves: Leaf[] = await (await post('search', {session, ply, color: turn, actions: choice})).json()
    const leads = await infer('leads', {leaves})
    move = bestLead(turn, choice, leads)
  } else move = choice
  if (!state.input?.legal[move]) throw Error('Invalid model move.')
  return move
}
